"""Graves on trapdoors. Crooked little headstones, outlined in mould green, pop up and sink again round the
bottom ring. Out of the four corner graves come stiff grey arms, reaching up the posts one shove per lead
note, with wrists that flop from side to side on the offbeat. In the breakdown there are only
eyes in the dark and four arms creeping higher. At the drop the village shambles anticlockwise: giants whose feet are on
the bottom ring, whose lolling heads are on the top one and whose bodies show as they pass a post. One leg steps, the
other drags. They walk into the posts, stagger, and shamble back in sickly mauve. Later there's a dance in the
graves, two crowds that walk through each other, and hands climbing over hands. In the last bars before each drop
everything ducks back into the ground."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Zombie Village", "artist": "Ardalan", "bpm": 124.0, "seconds": 325}
SWATCHES = {"mould": "#4fae12", "mauve": "#a22fae", "bone": "#aebcab", "eye": "#ffd21c"}
#          where on the ring, half width, lean
STONES = ((0.30, 0.14, 0.5), (1.71, 0.16, -0.7), (2.36, 0.13, 0.8), (0.67, 0.16, -0.4),
          (3.64, 0.14, 0.6), (1.31, 0.15, 0.3), (2.74, 0.16, -0.6), (3.27, 0.16, -0.3))
CROWD = (1.0, 2.38, 3.66, 0.2)  # strung out unevenly, so posts take turns showing a body
EYES = (0.42, 2.8, 1.6, 3.3, 0.8, 2.25)


def setup(cube):
    at = Place(cube)
    x, z, y = at.x, at.z, at.up
    u = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                  [(x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2], 3 + (z + 1) / 2) % 4  # anticlockwise from above
    u, y = u.astype(np.float32), y.astype(np.float32)
    low, high = np.flatnonzero(y < 0.16), np.flatnonzero(y > 0.84)
    near = np.round(u) % 4
    post = np.flatnonzero(np.abs(gap(u, near)) < 0.15)  # with the corners at both ends
    return {"hero": Hero("lead", 280, 900), "score": Score(), "clock": 0.0,
            "low": (low, u[low], y[low]), "high": (high, u[high], y[high]),
            "post": (post, near[post].astype(int), y[post], gap(u, near)[post]),
            "pop": np.zeros(len(STONES)), "reach": np.zeros(4), "notes": 0, "stone": 0, "blink": np.zeros(len(EYES)),
            "loll": 0.0, "lolls": 1.0, "burst": 9.0, "flare": 0.0, "duck": 0.0}


def gap(u, there):
    """Signed way round the ring, in edges, -2 to 2."""
    d = u - there
    return d - 4 * np.rint(0.25 * d)


def block(d, half, edge=0.012):
    return np.clip((half - np.abs(d)) / edge, 0, 1)


def gait(t):
    """Leading foot, dragged foot and head after t beats of walking."""
    n = np.floor(t)
    p = t - n
    step = 1 - (1 - min(1.0, p / 0.3)) ** 2
    return 0.25 * (n + step), 0.25 * (n + p**2) - 0.02, 0.25 * (n + p * p * (3 - 2 * p))


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["pop"][:], st["reach"][:], st["blink"][:] = 0, 0, 0
        st.update(clock=0.0, burst=9.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    low, lu, ly = st["low"]
    high, hu, hy = st["high"]
    post, which, py, side = st["post"]

    st["clock"] += beats
    if ear.beat:  # keep in step with the kick
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    if s.drop:
        st.update(clock=0.0, burst=0.0)
    st["burst"] += beats
    t = st["clock"]
    p = t % 1.0
    offbeat = 1.0 if int(np.floor(t + 0.5)) % 2 else -1.0  # the wrists turn over between the beats
    st["flare"] *= np.exp(-beats / 0.35)
    if h.note:
        st["notes"] += 1
        st["flare"], st["lolls"] = 1.0, -st["lolls"]
        k = st["notes"] % 4
        st["reach"][k] = min(1.0, st["reach"][k] + 0.45)
        st["blink"][st["notes"] % len(EYES)] = 1.0
    st["loll"] += (st["lolls"] - st["loll"]) * (1 - np.exp(-beats / 0.15))
    st["blink"] *= np.exp(-beats / 1.1)
    st["reach"] *= np.exp(-beats / 5.0)

    party = s.storm > 0.45
    scene = (s.scene + 2 * (s.drops % 2 == 0)) % 4 if party else -1
    rest = 1 - s.drive

    inks = {"mould": 0, "mauve": 1, "bone": 2, "eye": 3}
    on_low, on_high, on_post = (np.zeros((4, len(part)), np.float32) for part in (low, high, post))

    def stones(much, tone):
        for (u0, half, lean), up in zip(STONES, st["pop"]):
            if up < 0.03:
                continue
            q = gap(lu, u0 + lean * 0.35 * ly) / half
            shape = (np.abs(q) < 1) * ((np.abs(q) > 0.70) | (ly > 0.10)) * (ly < 0.15 * up + 0.005)
            face = (np.abs(q) < 1) * (ly < 0.15 * up + 0.005) * 0.26
            on_low[inks[tone]] += np.maximum(shape * (0.5 + 0.6 * up), face) * much

    def arms(reach, much, tone):
        """A stiff forearm up each post, with a hand hanging off one side of its end."""
        top = 0.10 + 0.80 * reach[which]
        turn = offbeat * np.where(which % 2, 1, -1)
        limp = turn * side > 0
        arm = (py < top - 0.05) & (py > 0.02)
        hand = (py < top + 0.05) & (py > top - 0.15) & limp & (reach[which] > 0.04)
        on_post[inks[tone]] += arm * np.where(np.abs(side) < 0.072, 0.75, 0.50) * much
        on_post[2] += hand * (much * (0.8 + 0.6 * st["flare"]))

    def giants(places, tones, much, heading):
        """Feet, head, outstretched arms, and a body wherever a post is close enough to show one."""
        for k, ((lead, drag, head), tone) in enumerate(zip(places, tones)):
            way = heading[k]
            foot = block(gap(lu, lead + 0.10 * way), 0.16)
            foot = np.maximum(foot, 0.5 * block(gap(lu, drag - 0.16 * way), 0.11) * (ly < 0.10))
            on_low[inks[tone]] += foot * much
            tip = 0.07 * st["loll"] * (1 if k % 2 else -1)
            d = gap(hu, head + tip) * way
            skull = block(d, 0.17)
            arm = (d > 0.20) * (d < 0.46) * (hy < 0.91) * 0.7
            hand = block(d - 0.48, 0.05) * ((hy > 0.90) == (offbeat > 0))
            on_high[inks[tone]] += (skull * (0.75 + 0.35 * h.level) + arm + hand) * much
            on_high[2] += skull * (st["flare"] * 0.7 * much)
            here = np.abs(gap(which.astype(np.float32), head)) < 0.36
            if here.any():
                lean = np.where(py < 0.45, side * way < 0.045, side * way > -0.045)  # hips behind, chest in front
                body = here & (py > 0.14) & (py < 0.80) & lean & (np.abs(py - 0.45) > 0.02)
                on_post[inks[tone]] += body * much

    if scene in (0, 2):
        k = t % 32
        if scene == 0:  # all one way, into the posts, and all the way back
            out, bump = min(k, 16.0), k - 16
            back = max(0.0, k - 18)
            places, heading = [], [1 if k < 17 else -1] * 4
            for i in range(4):
                late = 0.12 * (i % 3)
                a = gait(max(0.0, out - late) if k < 16 else 16.0)
                b = gait(max(0.0, back - late))
                stagger = -0.10 * np.sin(np.pi * min(1.0, bump / 1.5)) if bump > 0 else 0.0
                places.append([CROWD[i] + v - w + stagger for v, w in zip(a, b)])
            tone = "mould" if k < 16.5 else "mauve"
            giants(places, [tone] * 4, alive, heading)
            if 0 < bump < 2:  # the post rings where the first one hits it
                ring = np.clip(1.5 - np.abs(py - 0.45) / (0.10 + 0.35 * bump), 0, 1) * np.exp(-bump / 0.6) * (which == 1)
                on_post[2] += ring * (alive * 0.8)
        else:  # two crowds that walk through each other
            there = gait(t % 16)
            places = [[CROWD[i % 3] + 0.6 * (i // 3) + v * (1 if i % 2 else -1) for v in there] for i in range(4)]
            giants(places, ["mould" if i % 2 else "mauve" for i in range(4)], alive, [1 if i % 2 else -1 for i in range(4)])
    elif scene == 1:  # a dance in the graves: two arms up, two down, and the stones jump
        turn = (np.arange(4) + int(t) // 2) % 2  # they swap places every two beats
        slide = min(1.0, (t % 2) * 3)
        up = np.where(turn, 0.15 + 0.7 * slide, 0.85 - 0.7 * slide)
        arms(np.clip(up + 0.1 * ear.thump, 0, 1), alive, "mould" if int(t) // 8 % 2 else "mauve")
        beat = int(t) % 2
        st["pop"] = np.where(np.arange(len(STONES)) % 2 == beat, np.minimum(1, 0.3 + p * 4), np.maximum(0, 1 - 2.5 * p))
        stones(alive, "mould")
        d = np.abs(gap(hu, np.round(hu)))
        on_high[2] += (d < 0.26) * (d > 0.10) * (st["flare"] ** 2 * alive)
        for k, u0 in enumerate((0.5, 1.5, 2.5, 3.5)):  # one looks in over the edge of every side, head lolling
            on_high[1 if int(t) // 8 % 2 else 0] += block(gap(hu, u0 + 0.12 * st["loll"] * (1 if k % 2 else -1)), 0.17) * (alive * (0.5 + 0.4 * h.level))
    elif scene == 3:  # hands climb over hands, up two posts and then the other two
        near = (which + int(t) // 8) % 2 == 0
        pair = np.where(near, 1.0, 0.5)  # the other two posts follow, half as bright
        climb = t % 8
        for j in range(4):
            n = np.floor(climb)
            rise = 0.06 + 0.125 * (n + (min(1.0, p / 0.35) if (int(n) + j) % 2 else 0.0)) - 0.22 * j
            left = (side > 0) == bool(j % 2)
            grip = pair * left * block(py - rise, 0.065, 0.01) * (rise > 0)
            wrist = pair * left * (py < rise - 0.075) * (py > rise - (0.44 if j < 2 else 0.20)) * 0.5
            on_post[2] += grip * (alive * (0.75 + 0.5 * st["flare"]))
            on_post[1 if j % 2 else 0] += wrist * (alive * 1.4)
        st["pop"] = np.maximum(st["pop"] * np.exp(-beats / 0.8), 0)
        if ear.beat:
            st["stone"] += 1
            st["pop"][[(st["stone"] + j) % 8 for j in (0, 3, 5)]] = 1.0
        stones(alive, "mould")
        around = gap(hu, gait(t % 16)[0]) % 2.0
        on_high[1] += block(around - 1, 0.20) * (alive * (0.5 + 0.5 * h.level))
    else:
        # --- the graveyard: stones pop up a few at a time, arms answer the lead ------------------
        many = min(5, 3 + s.opened // 24) if not s.drops else 4
        st["pop"] *= np.exp(-beats / (2.2 + 3 * rest))
        if ear.beat and s.drive > 0.4:
            st["stone"] += 1
            for j in range(many):
                st["pop"][(st["stone"] + 3 * j) % len(STONES)] = 1.0
        stones(alive * (1 - 0.5 * rest), "mould")
        creep = np.clip(0.15 + s.calm / 32, 0, 0.75) * np.array([1.0, 0.72, 0.86, 0.6]) if s.drive < 0.5 else 0.0
        # While the drums play the arms heave up and sink in turn, two on each beat
        heave = 0.0
        if s.drive > 0.5:
            heave = (0.30 + 0.10 * min(3, s.opened // 32)) * np.where(np.arange(4) % 2 == int(t) % 2, 1 - 0.5 * p, 0.45)
        arms(np.clip(np.maximum(st["reach"], np.maximum(creep, heave)), 0, 1) * (1 - 0.85 * st["duck"]), alive * (1 - 0.25 * rest), "mould")
        for u0, wide in zip(EYES, st["blink"]):  # eyes open for a note, and close slowly
            if wide > 0.05:
                d = np.abs(np.abs(gap(hu, u0)) - 0.085)
                on_high[3] += (d < 0.055) * (np.abs(hy - 0.93) < 0.09 * min(1.0, 2 * wide)) * (alive * (0.4 + 0.7 * wide))

    # Mist lies over the graves: long low banks of it, drifting round the ring, thicker while the drums play
    bank = np.sin(np.pi * (lu + 0.03 * t)) + 0.55 * np.sin(np.pi * (1.5 * lu - 0.05 * t) + 1.0)
    on_low[0] += (bank > (0.2 if s.drive > 0.5 else 0.5)) * (ly < 0.09) * (0.21 * alive * (1 - st["duck"]))

    st["duck"] += ((1.0 if s.togo < 8 else 0.0) - st["duck"]) * (1 - np.exp(-beats / (1.0 if s.togo < 8 else 0.1)))
    if st["duck"] > 0.01:  # they all duck before a drop
        st["pop"] *= np.exp(-beats * st["duck"])
        for part in (on_low, on_high, on_post):
            part *= 1 - 0.6 * st["duck"]

    if st["burst"] < 2.5:  # the trapdoors bang open and light runs out of each corner grave
        d = np.abs(gap(lu, np.round(lu)))
        edge = 0.42 * st["burst"]
        on_low[3] += np.clip(1.5 - np.abs(d - edge) * 26, 0, 1) * (1 - st["burst"] / 2.5)
    paint = np.stack([c[name] for name in inks])
    for part, amount in ((low, on_low), (high, on_high), (post, on_post)):
        rgb[part] += amount.T @ paint
    rgb *= max(s.light, 0.7 * s.hero_light)
