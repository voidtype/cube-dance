"""Two hellhounds on one chain. Red eye pairs strain at the two ends of a chain of iron links that
runs half way round a crooked loop of the frame. Every other beat one lunges, the links snap taut and
flash, and the other is dragged after it. At the drop the chain bursts at its middle link, both beasts
leap across the cube and then run loose on two different loops, dragging their broken ends, with rows
of white teeth that bite on every stab. Later a whole side of the cube is the mouth: teeth along its top
and bottom, slamming shut up and down the posts. In a breakdown the eyes blink in the dark while the
chain is forged again, link by link, so there's something to break next time."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, ball, skin, turned

API = 1
SONG = {"title": "Chella Ride - EP Version", "artist": "Dog Blood", "bpm": 130, "seconds": 230}
SWATCHES = {"eye": "#ff0a04", "fur": "#8a1200", "iron": "#8fb0d8", "tooth": "#fff2dc", "spark": "#ff9a30"}
LOOPS = ((0, 4, 6, 7, 3, 1), (2, 0, 1, 5, 7, 6))  # two crooked hexagons, neighbouring corners all the way


def setup(cube):
    legs = []
    for loop in LOOPS:
        legs.append([(*cube.route(a, loop[(i + 1) % 6]), i) for i, a in enumerate(loop)])
    g = Place(cube)
    half = np.abs(cube.xyz).max()
    mouths = []
    for axis, sign in ((2, 1), (0, 1), (2, -1), (0, -1)):  # the four sides, each one a mouth
        side = np.flatnonzero(cube.xyz[:, axis] * sign > half - 0.55)
        mouths.append((side, cube.xyz[side, 2 - axis] / half, cube.xyz[side, 1] / half))
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "legs": legs, "mouths": mouths,
            "where": [0.5, 3.4], "lunge": 9.0, "who": 0, "middle": 2.0, "taut": 0.0, "forge": 1.0, "bite": [9.0, 9.0],
            "turn": 0, "beats": 0, "wide": 0.0, "blink": 0.0, "shut": 9.0, "side": 0, "loose": 0.0, "bites": 0}


def gate(d, half, edge=0.012):
    """A block with hard sides."""
    return np.clip(0.5 + (half - np.abs(d)) / (2 * edge), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        st.update(lunge=9.0, taut=0.0, bite=[9.0, 9.0], shut=9.0)
    if s.drop:
        st.update(forge=0.0, loose=1.0, bites=0)
        st["where"] = [st["middle"] - 1.2, 2.5]
    if s.calm > 3 and s.since > 8:  # the chain is made again in the quiet
        st["loose"] = 0.0
        st["forge"] = min(1.0, st["forge"] + beats / 14)
    loose = st["loose"] > 0.5
    st["blink"] += beats
    for k in (0, 1):
        st["bite"][k] += beats
    st["shut"] += beats
    st["lunge"] += beats
    st["taut"] *= np.exp(-beats / 0.45)

    awake = min(1.0, 0.25 + 1.6 * f.energy)
    # the lids come down now and then, in the quiet more often
    lid = 1 - gate((st["blink"] % 7.3) - 3.0, 0.16) * (s.drive < 0.6)
    lids = (lid, 1 - gate((st["blink"] % 5.1) - 1.0, 0.16) * (s.drive < 0.6))

    def blocks(loop, draw):
        for idx, along, i in st["legs"][loop]:
            draw(idx, along + i)

    def beast(loop, at, head, size, lid, bite, tail, body):
        def draw(idx, u):
            d = ((u - at + 3) % 6 - 3) * head  # ahead is positive
            if d.max() < (-1.8 if tail else -0.9) or d.min() > 0.8:
                return
            eyes = np.maximum(gate(d - 0.075 * size, 0.042 * size), gate(d + 0.075 * size, 0.042 * size)) * lid
            ribs = gate(((-d - 0.2) % 0.17) - 0.085, 0.035) * ((d < -0.2) & (d > -0.2 - body)) * np.clip(1.2 + d / max(body, 0.1), 0, 1)
            rgb[idx] = rgb[idx] * (1 - gate(d, 0.17 * size))[:, None] + c["eye"] * (1.6 * eyes)[:, None]
            rgb[idx] += c["fur"] * (0.8 * ribs * (0.45 + 0.55 * ear.thump))[:, None]
            if tail:
                links = gate((d % 0.15) - 0.075, 0.04) * ((d < -0.85) & (d > -1.75))
                rgb[idx] += c["iron"] * (0.30 * links)[:, None]
            if bite < 1.4:  # two rows of teeth either side of the eyes, closing on them
                open_ = 0.30 * np.exp(-bite / 0.12) + 0.17 * size
                e = np.abs(d) - open_
                teeth = gate((e % 0.105) - 0.04, 0.03) * (e > 0) * (e < 0.44)
                rgb[idx] += c["tooth"] * (1.35 * teeth * np.exp(-max(0, bite - 0.25) / 0.3) * s.hero_light)[:, None]
        blocks(loop, draw)

    if not loose:
        # --- chained ---------------------------------------------------------------------
        if ear.beat and s.drive > 0.35:
            st["beats"] += 1
            if st["beats"] % 2 == 0:
                st["who"] ^= 1
                st["lunge"] = 0.0
        x = st["lunge"]
        side = 1 if st["who"] else -1
        pull = np.clip(x / 0.5, 0, 1) ** 2
        if x - beats < 0.5 <= x:
            st["taut"] = 1.0
        drag = np.clip((x - 0.5) / 0.35, 0, 1)
        first, second = 0.55 * pull, 0.55 * drag  # the one that lunges goes first, the other is yanked along
        st["middle"] += way * 0.02 * beats
        sway = 0.10 * np.sin(st["blink"] * np.pi / 8) * (1 - s.drive)
        m = st["middle"]
        lead_, tow = side * (first - 0.275), side * (second - 0.275)
        a = m - 1.25 + (lead_ if side < 0 else tow) - sway
        b = m + 1.25 + (lead_ if side > 0 else tow) + sway
        st["where"] = [a, b]
        run = st["taut"]
        forge = st["forge"]

        def chain(idx, u):
            d = (u - a) % 6
            long = b - a
            on = (d > 0.2) & (d < long - 0.2)
            n = d / long * 17  # 17 links, so they stretch
            made = np.minimum(d, long - d) / long * 2 < forge
            link = gate(n % 1 - 0.5, 0.33, 0.04)
            odd = np.floor(n) % 2
            sag = 0.10 + 0.09 * odd + 0.05 * np.sin(TAU * (n / 6 - st["blink"] / 4))
            fire = np.clip(1 - np.abs(np.minimum(d, long - d) / long * 2 - forge) * 14, 0, 1) * (forge < 0.99)
            lit = (sag * awake * (1 - run) + run * (0.75 + 0.35 * odd)) * made
            rgb[idx] += c["iron"] * (link * on * lit)[:, None] + c["spark"] * (1.2 * link * on * fire * awake)[:, None]
        blocks(0, chain)
        for k, (at, head) in enumerate(((a, -1), (b, 1))):
            strain = 1 + 0.25 * run
            if h.note and k == st["who"] and s.drive > 0.6 and st["bite"][k] > 0.9:
                st["bite"][k] = 0.0
            both = awake if k == 0 or s.opened > 16 or s.drops else 0.0  # one wakes, then the other
            beast(0, at, head, strain, lids[k] * max(both, 0.35 * awake), st["bite"][k], False, 0.6 * s.drive)
        rgb *= s.light
    else:
        # --- loose -----------------------------------------------------------------------
        kind = (s.scene + s.drops - 1) % 3 if s.since < 900 else 0
        pace = way * (0.42 + 0.45 * ear.thump) * (0.3 + 0.7 * s.drive)  # they bound on the kick
        st["where"][0] += beats * pace
        st["where"][1] -= beats * pace * (1 if s.drops % 2 else -1)
        if h.note and st["shut"] > 0.8:
            st["bites"] += 1
            st["turn"] ^= 1
            st["bite"][st["turn"]] = 0.0
            st["shut"] = 0.0
            if st["bites"] % 4 == 1:
                st["side"] = (st["side"] + (2 if s.drops % 2 else 1)) % 4
        flip = 1 if s.drops % 2 else -1
        if s.since < 5:  # the middle link goes, and the pieces fly both ways
            m, t = st["middle"], s.since

            def burst(idx, u):
                d = np.abs((u - m + 3) % 6 - 3)
                n = d / (1 + 0.9 * t)  # the gaps grow as the pieces scatter
                part = gate(n % 0.15 - 0.075, 0.045 / (1 + 0.7 * t)) * (d > 0.75 * t) * (n < 1.25)
                rgb[idx] += (c["iron"] * 0.6 + c["spark"] * 0.6) * (1.2 * part * np.exp(-t / 1.6))[:, None]
            blocks(0, burst)
        if s.since < 2.6:  # both spring over the middle at once
            t = s.since / 2.6
            for k in (-1, 1):
                p = turned(f.cube.xyz, at=(k * (1.9 - 3.8 * t), -1.0 + 5.2 * t * (1 - t), k * 0.9))
                hide = skin(ball(p, 0.95), 0.13)
                stripes = gate((p[:, 1] * 3.2) % 1 - 0.5, 0.33, 0.06)
                rgb += c["eye"] * (1.3 * hide * (1 - t) ** 0.4)[:, None] + c["tooth"] * (1.2 * hide * stripes * (t < 0.55))[:, None]
        maw = kind == 1
        if maw:
            idx, across, up = st["mouths"][st["side"]]
            x = st["shut"]
            close = 0.86 * np.clip(x / 0.16, 0, 1) ** 2 * (1 - np.clip((x - 0.4) / 0.5, 0, 1))
            lip = 1.0 - close  # height of the gums, 1 is wide open
            rail, post = np.abs(up) > 0.62, np.abs(across) > 0.62
            glow = 0.45 + 0.95 * np.exp(-max(0, x - 0.2) / 0.5)
            # five blunt teeth along the top and five along the bottom, set between each other
            tooth = gate((across * 2.2 + 0.25 * np.sign(up)) % 1 - 0.5, 0.27, 0.02) * rail * ~post
            jaw = gate(np.abs(up) - lip + 0.02, 0.15, 0.02) * post  # the bite runs up and down the posts
            rgb[idx] *= 1 - 0.8 * (tooth + jaw).clip(0, 1)[:, None]
            rgb[idx] += c["tooth"] * ((tooth * (0.25 + 0.75 * close) + jaw) * glow)[:, None]
            rgb[idx] += c["eye"] * (0.45 * close * post * (np.abs(up) > lip + 0.15))[:, None]
        for k in (0, 1):
            head = way * (1 if k == 0 else -flip)
            loop = k if kind != 2 else 0  # in the third part they hunt on one loop and meet
            beast(loop, st["where"][k], head, 1.25 + 0.2 * ear.thump, lids[k], 9.0 if maw else st["bite"][k], True, 0.65)
        if ear.snap and not maw and s.storm > 0.5:
            st["taut"] = 0.8
        if kind == 2:  # sparks where claws strike: the bottom corners on the snare
            rgb += c["spark"] * (st["taut"] * gate(st["at"].arm, 0.10) * (st["at"].y < 0))[:, None]
        rgb *= s.light
