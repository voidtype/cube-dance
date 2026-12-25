"""A cumbia of forgetting, danced round a fire at night while an owl watches.

Skirts: solid bells of cloth, one clay and one turquoise, that you only see where the frame cuts them.
They go round with the cumbia limp, a quick step then a dragged foot, and fling out on the step.
Fire: a glow on the ground that the dancers cross as shadows. When it catches, one burning edge eats
its way through the frame from a corner and leaves the dark behind it.
Owl: every note of the melody is a barred feather, opening from its quill along an edge.
Olvido: nothing fades here. Feathers, footprints and embers crumble, speck by speck, until they're forgotten.

Candles: the dancers carry lights, as they do in a real cumbia. Small flames walk the frame, up a post,
along a rail and down the next, with the same limp, and flare when they meet a partner going the other way.

Intro: a few embers, one footprint a step, feathers in the dark; then one candle walks in, then another.
When the band comes in the fire front crosses the cube and the dancers stand in what it burned: two bells
on opposite corners, two skirts flung flat that turn pale where they cross, only the candles, then two
skirts held up like doors that whirl and trade corners. The
quiet part is the owl: two amber eyes in the top corners that blink, and one hard beam of moonlight that
jumps to wherever it looks. After the dark the owl strikes: two pale wings, wide open on the first beat,
beat down once and then fly with the steps. When the drums return it dives, one white sheet falling
through the frame, and uncovers a single great skirt as big as the cube, its coloured panels passing from
post to post.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside as solid, slab, turned

API = 1
SONG = {"title": "Cumbia del Olvido", "artist": "Nicola Cruz", "bpm": 170, "seconds": 215}
SWATCHES = {"clay": "#d63c12", "turquoise": "#08b8a0", "ember": "#ff5208", "bone": "#ffcf8c",
            "amber": "#ff9a10", "night": "#1c1470", "umber": "#5a1a06"}
KNOBS = {"feathers": Knob(1.0, 0, 1.5), "skirts": Knob(1.0, 0.2, 1.4), "fire": Knob(1.0, 0, 1.5)}
PADS = {"catch fire": Pad("fire", "ember"), "owl": Pad("hold", "amber")}


def setup(cube):
    at = Place(cube)
    for name in ("x", "up", "around", "lane", "grain", "gaps"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    xz = cube.corner_xyz
    ring = lambda up: sorted((i for i in range(8) if (xz[i, 1] > 0) == up),
                             key=lambda i: np.arctan2(xz[i, 2], xz[i, 0]) % (2 * np.pi))
    low, high = ring(False), ring(True)
    # Where a feather can lie: four posts, then the four rails above. The strips of an edge lie side
    # by side, so a feather is long on one, its quill, and shorter on the others.
    slots = []
    for a, b in [(low[i], high[i]) for i in range(4)] + [(high[i], high[(i + 1) % 4]) for i in range(4)]:
        idx, along = cube.route(a, b)
        strips = np.unique(at.run[idx])
        side = np.searchsorted(strips, at.run[idx])
        slots.append((idx, along.astype(np.float32), np.array([1.0, 0.72, 0.5], np.float32)[side % 3]))
    # The candles' path: up a post, along the top, down the next, along the ground, and so on round
    path = []
    for i in (0, 2):
        path += [(low[i], high[i]), (high[i], high[i + 1]), (high[i + 1], low[i + 1]), (low[i + 1], low[(i + 2) % 4])]
    legs = [cube.route(a, b) for a, b in path]
    way = np.concatenate([n + along for n, (_, along) in enumerate(legs)])
    order = np.argsort(way)
    return {"perch": np.asarray(cube.corner_xyz, np.float32)[high], "walk": np.concatenate([idx for idx, _ in legs])[order], "way": way[order].astype(np.float32), "dive": 99.0, "dives": 0,
            "hero": Hero("lead", 290, 760), "score": Score(), "at": at, "high": high, "xyz": cube.xyz.astype(np.float32), "low": low, "slots": slots,
            "prints": [cube.route(low[i], low[(i + 1) % 4]) for i in range(4)],
            "tongue": 0.55 + 0.45 * at.lane, "ground": np.flatnonzero(at.up < 0.43), "feathers": [], "marks": [], "slot": 0, "usual_pitch": 0.3, "foot": 0,
            "goal": 0.0, "turn": 0.0, "fling": 0.0, "parity": 0, "steps": 0, "lick": 0.0,
            "loud": 0.0, "usual": 0.0, "full": 1e-3, "heard": 0.0, "dance": 0.0, "caught": 0, "age": 99.0,
            "part": 0, "owl": 0.0, "stare": 0.0, "head": 0, "since_step": 9.0, "door": 0.25 * np.pi, "front": False, "wing": 0.0, "wait": 0.0}


def candle(st, rgb, at, way, tone, tip, power, size, tail):
    """One light on the path, hard in front, with a wake of specks that are soon forgotten."""
    reach = size + tail
    for lap in (-8, 0, 8):
        a, b = np.searchsorted(st["way"], (at + lap - reach, at + lap + reach))
        if a == b:
            continue
        idx, v = st["walk"][a:b], (st["way"][a:b] - at - lap) * way
        head = np.abs(v) < size
        wake = (v <= -size) & (st["at"].grain[idx] > 0.35 - 0.65 * (v + size) / tail)
        rgb[idx] = np.maximum(rgb[idx] * (1 - head)[:, None], (tip * (head * power)[:, None] + tone * (wake * 0.55 * power)[:, None]))


def render(f, rgb):
    st, g, c, k = f.state, f.state["at"], f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span, dt = s.ear, s.span, f.dt
    beats, way = dt / span, 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["feathers"].clear(), st["marks"].clear()
        st.update(age=99.0, usual=0.0, loud=0.0, dance=0.0, caught=0, heard=0.0, owl=0.0, wait=0.0, dive=99.0, dives=0)
    alive = min(1.0, 3 * f.energy)
    slow = 2 if span < 0.5 else 1  # the feet go at half the counted beat

    # --- has the band come in? ------------------------------------------------------
    wave = f.audio.wave
    now = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else 0.2 * f.audio.level
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-beats / 2))
    st["usual"] += (now - st["usual"]) * (1 - np.exp(-beats / (4 if st["heard"] < 12 else 32)))
    st["full"] = max(st["loud"], st["full"] * np.exp(-dt / 300), 1e-3)
    st["heard"] += beats * (alive > 0.5)
    st["wait"] = max(0.0, st["wait"] - beats)
    st["age"] += beats
    st["dive"] += beats
    jump = st["heard"] > 16 and st["loud"] > 1.65 * st["usual"] and st["age"] > 64
    if jump:
        st["wait"] = 2.0
    catch = st["age"] > 64 and (s.drop or st["wait"] > 0 and (ear.beat or ear.kick))
    if catch or f.pad["catch fire"].pressed:
        # The burning front crosses the cube the first time, and whenever the pad asks for it
        st["front"] = f.pad["catch fire"].pressed or not st["caught"]
        st["wait"], st["age"], st["dance"], st["part"] = 0.0, 0.0, 1.0, st["steps"]
        st["caught"] += 1
        st["feathers"].clear(), st["marks"].clear()  # it burns what was there
        st["fling"], st["owl"] = 1.0, 0.0  # the owl is gone at once
        st["wing"], st["dive"], st["dives"] = 1.0, 99.0, 0
    elif s.drop and st["caught"] and st["age"] > 8:  # the drums come back while the owl is flying
        st["dive"], st["part"], st["fling"], st["dance"] = 0.0, st["steps"], 1.0, 1.0
        st["dives"] += 1
    weight = st["loud"] / st["full"]
    # Without a moment to start the dance, it gathers by itself after a long while
    song = f.track.phrase if f.track else None
    late = song and song.kind in ("chorus", "outro") and st["heard"] > 4  # mixed in halfway
    begun = 1.0 if st["caught"] or late else float(np.clip((st["heard"] - 230) / 40, 0, 1))
    goal = begun * np.clip((weight - 0.52) / 0.2, 0, 1) if st["age"] > 12 else 1.0
    st["dance"] += (goal - st["dance"]) * (1 - np.exp(-beats / (2 if goal > st["dance"] else 5)))
    dance = st["dance"] = float(st["dance"])
    if st["age"] < 0.5:
        weight = 1.0
    owl = max(f.pad["owl"].held, (1 - dance) * alive * (1.0 if st["caught"] else float(np.clip((0.68 - weight) / 0.15, 0, 1))))
    st["owl"] += (owl - st["owl"]) * (1 - np.exp(-beats / 4))
    owl = st["owl"] = float(st["owl"])

    # --- the limp: a quick step, then the other foot dragged after it ------------------
    st["since_step"] += beats
    st["fling"] *= np.exp(-beats / 1.1)
    if ear.beat:
        st["parity"] += 1
        if st["parity"] % slow == 0:
            st["steps"] += 1
            st["goal"] += way / 20
            st["since_step"], st["fling"] = 0.0, max(st["fling"], 0.75)
            if dance < 0.6:
                st["foot"] += 1
                st["marks"] = st["marks"][-7:] + [[0.0, st["foot"]]]
    st["goal"] += way * beats / 130 * alive
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats * 2.6))
    turn, fling = float(st["turn"]), float(st["fling"])
    scene = (st["steps"] - st["part"]) // (32 // slow) if st["age"] < 900 else st["steps"] // (32 // slow)
    second = st["caught"] >= 2

    # --- fire on the ground, with flickering tongues on every strip ---------------------
    st["lick"] += way * dt * (0.8 + ear.rumble)
    t = st["lick"]
    tongues = lambda i: 0.6 + 0.4 * np.sin(9 * t * st["tongue"][i] + 40 * g.lane[i]) * np.sin(5.3 * t + 17 * g.lane[i])
    burst = float(np.exp(-st["age"] / 3.5))
    low = st["ground"]
    tall = (0.10 + 0.06 * dance + 0.07 * ear.rumble + 0.12 * burst) * st["tongue"][low] * (0.6 + 0.6 * tongues(low))
    flame = np.clip(1 - g.up[low] / tall, 0, 1) ** 0.7
    # Two dancers' shadows cross it. Once they dance it's a bonfire on one side, and the other is black
    pair = np.abs((g.around[low] - turn) * 2 % 1.0 - 0.5) * 2
    side = np.abs((g.around - 0.125 + 0.6 * turn + 0.5) % 1.0 - 0.5) < 0.5 - 0.36 * dance
    fire = flame * (0.34 + 0.24 * dance) * (1 - 0.95 * (pair > 0.62)) * side[low] * alive * k["fire"]
    rgb[low] += (c["umber"] + (c["ember"] - c["umber"]) * flame[:, None]) * fire[:, None]
    # Sparks climb off it
    rise = (g.up * 0.9 - 0.35 * t * (0.6 + 0.8 * g.lane) + g.lane * 7) % 1.0
    spark = np.flatnonzero((rise > 0.975) & (g.lane < 0.25 + 0.3 * dance) & side)
    rgb[spark] += c["ember"] * ((1 - 0.6 * g.up[spark]) * 0.55 * alive)[:, None]

    # --- footprints, forgotten one by one ------------------------------------------------
    for mark in st["marks"]:
        mark[0] += beats
    st["marks"] = [m for m in st["marks"] if m[0] < 11]
    for old, n in st["marks"]:
        idx, along = st["prints"][n // 3 % 4]
        foot = np.abs(along - (n % 3 + 0.5) / 3) < (0.10 if n % 2 else 0.065)
        left = g.grain[idx] > old / 11
        tone = c["turquoise"] if n % 2 else c["clay"]
        rgb[idx] += tone * (foot * left * (0.50 + 0.9 * np.exp(-old / 1.2)) * (1 - dance) * (1 - 0.6 * owl) * alive)[:, None]

    # --- skirts -----------------------------------------------------------------------
    if dance > 0.02:
        opened = 1 - np.exp(-st["age"] / 1.6)
        # The wings and the great skirt are kept for the second half
        look, stand = (0, 1, 3, 1, 0)[scene % 5], scene % 5 == 3
        if second:
            on_from = scene if st["dives"] else scene - 2
            look, stand = (2, 0) if on_from < 0 else ((4, 0), (3, 0), (2, 0), (1, 1))[on_from % 4]
        lit = dance * k["skirts"] * opened * (0.62 + 0.38 * fling)
        if look == 0:  # two bells of cloth on opposite corners, each a solid the frame cuts through
            for n, tone in enumerate((c["clay"], c["turquoise"])):
                a = 2 * np.pi * (turn + n / 2)
                # They dance at a post, close in, then hurry along the side to the next
                q = a / (np.pi / 2) - 0.5
                leg = float(np.clip((q % 1.0 - 0.36) / 0.28, 0, 1))
                a = np.pi / 2 * (q // 1 + 0.5 + leg * leg * (3 - 2 * leg))
                out = 1.2 + 0.28 * abs(np.sin(2 * a))
                body = turned(st["xyz"], roll=0.30 * (fling - 0.35) * (1 - 2 * n), at=(out * np.cos(a), 0, out * np.sin(a)))
                y = body[:, 1]
                hem = -1.12 + 0.55 * fling
                wide = 0.22 + (0.42 + 0.22 * fling) * np.clip(0.95 - y, 0, 2.1)
                d = np.maximum(np.hypot(body[:, 0], body[:, 2]) - wide, np.maximum(hem - y, y - 0.95))
                cloth = solid(d)
                lip = cloth * (y < hem + 0.17)
                tier = (y - hem) / 0.42 % 1.0 > 0.16  # flounces, with a dark seam between them
                rgb *= (1 - cloth * dance)[:, None]
                rgb += tone * (cloth * tier * (1 - lip) * lit * 1.1)[:, None] + c["bone"] * (lip * lit)[:, None]
        elif look == 1 and stand:
            # Two skirts held up like doors, crossed from corner to corner: clay has two posts and
            # turquoise the others. Every other step they whirl a quarter round and change places.
            # The dancer whose step it is kicks up her hem, and the other's hangs to the ground.
            step = st["steps"] - st["part"]
            post = np.pi * (0.25 + 0.5 * (st["steps"] // 2))
            st["door"] = max(st["door"], post - np.pi / 2)  # never more than a quarter round behind
            st["door"] += (post - st["door"]) * (1 - np.exp(-beats * 3.2 * abs(way)))
            lean = 0.10 * (fling - 0.4) * (1 - 2 * (step % 2))
            x, y, z = st["xyz"].T
            for n, tone in enumerate((c["clay"] * 1.1, c["turquoise"])):
                a = float(st["door"]) + n * np.pi / 2
                hem = -1.0 + (0.75 * fling if step % 2 == n else 0.0)
                door = solid(np.abs(x * np.cos(a) + z * np.sin(a) + lean * y) - 0.30) * (y > hem) * (y < 1.02)
                rgb *= (1 - door * dance)[:, None]
                rgb += np.where((y < hem + 0.17)[:, None], c["bone"], tone) * (door * lit)[:, None]
        elif look == 1:  # two skirts flung flat: sheets that rock against each other
            rock = 0.34 + 0.34 * fling
            a = 2 * np.pi * turn
            one = solid(slab(turned(st["xyz"], yaw=2 * a, roll=rock, at=(0, 0.12, 0)), 0.17))
            two = solid(slab(turned(st["xyz"], yaw=2 * a + 0.5, roll=-rock, at=(0, -0.2, 0)), 0.17))
            both = one * two
            rgb *= (1 - np.maximum(one, two) * dance)[:, None]
            rgb += c["clay"] * ((one - both) * lit * 1.2)[:, None] + c["turquoise"] * ((two - both) * lit * 1.1)[:, None]
            rgb += c["bone"] * (both * lit * 1.3)[:, None]
        # Wings: barred feathers from the owl's back round to the front, beating with the step
        if look == 2:
            strike = float(np.exp(-st["age"] / 2.4)) if second else 0.0
            goal = 0 if st["age"] < 2 else st["steps"] % 2  # the first beat is one great stroke down
            st["wing"] += (goal - st["wing"]) * (1 - np.exp(-beats * 1.6))
            home = 0.125 + 0.25 * ((scene // 4 + st["caught"]) % 4)
            out = 2 * np.abs((g.around - home + 0.5) % 1.0 - 0.5)  # 0 at the back, 1 in front
            # Each wing is one long slanted blade. Its far end swings down almost to the ground
            # on one step and up on the next, so the posts show it passing at different heights.
            blade = 0.72 - (0.55 - 0.63 * float(st["wing"])) * out
            across = g.up - blade
            on = np.abs(across) < 0.15 - 0.04 * out + 0.20 * strike
            bar = (across * 8.5 + 0.5 * out) % 1.0 < 0.66 + 0.5 * strike
            wing = np.where(bar[:, None], c["bone"] * 1.1, c["umber"] * 0.25)
            wing[across < 0.085 * out - 0.12 - 0.17 * strike] = c["turquoise"]  # the trailing edge
            power = dance * (0.52 + 0.30 * fling + 0.5 * strike)
            rgb *= (1 - 0.9 * on * dance)[:, None]
            rgb += wing * (on * power)[:, None]
            if st["dives"]:  # after the dive its mate flies too, from the other side and on the other foot
                over = g.up - 0.72 + (0.55 - 0.63 * (1 - float(st["wing"]))) * (1 - out)
                mate = np.abs(over) < 0.11 + 0.04 * out
                cross = mate & on
                rgb[mate] = (c["clay"] * power)[None] * ((over[mate] * 8.5) % 1.0 < 0.66)[:, None]
                rgb[cross] = c["amber"] * min(1.0, 1.6 * power)
        # Candles: the pale ones go one way, their turquoise partners the other, and they flare as they pass
        if look == 3:
            pale = [8 * (turn + n / 4) % 8 for n in range(4)]
            blue = [8 * (n / 3 + 0.05 - turn) % 8 for n in range(2 + min(1, st["dives"]))]
            power = float(dance * k["skirts"] * (0.7 + 0.3 * fling))
            for p in blue:
                candle(st, rgb, p, -1, c["turquoise"], c["turquoise"], power, 0.13, 0.4)
            for p in pale:
                met = min(abs((p - q + 4) % 8 - 4) for q in blue) < 0.34
                candle(st, rgb, p, 1, c["ember"], c["bone"], power * (1.3 if met else 1.0), 0.25 if met else 0.11, 0.4)
        # One great skirt as big as the cube. Its panels go round from post to post and two of the
        # five are only dark; the hem dips and swings, and kicks up on the step.
        if look == 4:
            hem = 0.17 + 0.30 * fling + 0.13 * np.sin(2 * np.pi * (g.around + 1.5 * turn))
            over = g.up - hem
            cloth = (over > 0) & (g.up < 0.86)
            panel = np.floor(5 * (g.around - 2 * turn)).astype(int) % 5
            tones = np.stack((c["clay"] * 1.1, c["turquoise"], c["umber"] * 0.12, c["amber"], c["umber"] * 0.12))
            skirt = tones[panel] * (0.62 + 0.38 * fling)
            skirt[(over < 0.07) & (panel != 2)] = c["bone"]
            rgb *= (1 - cloth * dance)[:, None]
            rgb += skirt * (cloth * dance * k["skirts"])[:, None]
        # The owl dives: a hard white sheet falls through the frame. Under it is still black.
        if st["dive"] < 2.2:
            sheet = turned(st["xyz"], yaw=2 * np.pi * turn, roll=0.30, at=(0, 1.15 - 1.45 * st["dive"] ** 1.3, 0))
            rgb *= (sheet[:, 1] > 0)[:, None]
            rgb += c["bone"] * (solid(slab(sheet, 0.36)) * 1.15)[:, None]

    # --- the fire catches: a burning edge goes out from one corner, and behind it is only dark ----
    if st["age"] < 14 and st["front"]:
        far = g.gaps[:, st["low"][0]]  # 1 is one edge away, 1.73 the far corner
        front = 0.62 + 0.24 * st["age"]
        behind = front - far
        rgb *= (np.clip(behind / 0.12 - 3.3, 0, 1) if dance > 0.02 else np.ones(len(far)))[:, None]
        edge = np.flatnonzero((behind > 0) & (behind < 0.38))
        char = np.flatnonzero((behind >= 0.38) & (g.grain > (behind - 0.38) / 0.5 + 0.35))
        hot = (1 - behind[edge] / 0.38)[:, None]
        rgb[edge] += (c["ember"] + (c["amber"] - c["ember"]) * hot) * ((0.75 + 0.25 * tongues(edge)) * k["fire"])[:, None]
        rgb[char] += c["ember"] * (0.45 * tongues(char) * k["fire"])[:, None]

    # --- candles before the dance, and the last one left burning under the owl ----------------
    few = int(st["heard"] > 56) + int(st["heard"] > 112) if not st["caught"] else 1
    for n in range(few if dance < 0.6 else 0):
        candle(st, rgb, (8 * turn + 3.4 * n) % 8, 1, c["ember"], c["bone"], float((1 - dance) * alive * (0.75 + 0.25 * fling)), 0.09, 0.5)

    # --- the owl looks down ------------------------------------------------------------
    if owl > 0.02:
        st["stare"] += beats
        st["head"] = int(st["stare"] // 16)
        into = st["stare"] % 16
        lid = np.clip(min(into, 16 - into) / 0.9, 0, 1) * np.clip(abs(into - 7.0) / 0.5 - 0.1, 0, 1)
        # Its gaze is a solid beam from its head to the ground, that holds still and then jumps
        look_at = 2.4 * (st["stare"] // 4 + 1 - np.exp(-3 * (st["stare"] % 4)))
        head = st["perch"][st["head"] % 4]
        ray = np.array([1.2 * np.cos(look_at), -1.3, 1.2 * np.sin(look_at)], np.float32) - head
        ray /= np.linalg.norm(ray)
        off = st["xyz"] - head
        deep = off @ ray
        beam = solid(np.sqrt(np.maximum(np.square(off).sum(axis=1) - deep * deep, 0)) - 0.24 * deep) * (deep > 0.9)
        rgb *= (1 - 0.8 * owl * beam)[:, None]
        rgb += c["night"] * (owl * 2.4 * beam)[:, None]
        for i in (0, 1):
            r = g.gaps[:, st["high"][(st["head"] + i) % 4]]
            pupil = 0.075 + 0.05 * h.level
            iris = np.clip((r - pupil) * 40, 0, 1) * np.clip((0.25 - r) * 30, 0, 1)
            open_ = np.clip((0.26 * lid - r) * 25, 0, 1) if lid < 1 else 1.0
            brow = np.exp(-np.square((r - 0.31) / 0.022)) * 0.7
            rgb *= (1 - owl * (r < 0.36))[:, None]
            rgb += c["amber"] * (iris * open_ * owl * 1.0)[:, None] + c["bone"] * (brow * owl * (0.3 + 0.7 * lid))[:, None]

    # The world makes way for the melody
    rgb *= (1 - (0.30 + 0.15 * (1 - dance)) * h.shine * min(1, k["feathers"]) * (1 - burst)) * s.light

    # --- the melody: feathers ------------------------------------------------------------
    st["usual_pitch"] += (h.pitch - st["usual_pitch"]) * (1 - np.exp(-beats / 12)) * h.on
    fresh = h.on and not st["feathers"] and 1 < st["age"] < 4  # a note held right through the drop
    if (h.note or fresh) and (not st["feathers"] or st["feathers"][-1][0] > 0.7):
        # High notes lie along the top, low ones down a post. In the dance the skirts have the
        # posts, so all the feathers go up to the top square.
        st["slot"] += (way or 1) * (1 if h.pitch >= st["usual_pitch"] else 2)
        slot = st["slot"] % 4 + 4 * (dance > 0.4 or h.pitch > st["usual_pitch"] + 0.03)
        lean = float(np.clip(0.5 + 1.2 * (h.pitch - st["usual_pitch"]), 0.36, 0.64))
        st["feathers"] = st["feathers"][-(1 if dance > 0.4 else 2):] + [[0.0, 0.0, slot, lean]]
    for one in st["feathers"]:
        if h.on and one is st["feathers"][-1]:  # while the note is held, the feather slides with its pitch
            lean = float(np.clip(0.5 + 1.2 * (h.pitch - st["usual_pitch"]), 0.3, 0.7))
            one[3] += (lean - one[3]) * float(1 - np.exp(-beats / 0.4))
        one[0] += beats
        one[1] += 0.0 if h.on and one is st["feathers"][-1] and one[0] < 4 else beats
    st["feathers"] = [p for p in st["feathers"] if p[1] < 3.2]
    for old, gone, slot, lean in st["feathers"]:
        reach = float(0.44 * (1 - np.exp(-old / 0.35)))  # it opens from the middle of the quill
        bright = float((0.34 + 0.76 * np.exp(-gone / 0.6)) * k["feathers"] * alive * s.hero_light)
        for other in ((0, 2) if dance > 0.5 else (0,)):
            idx, along, long = st["slots"][slot // 4 * 4 + (slot + other) % 4]
            v = along - lean + 0.02 * float(np.sin(1.5 * old))  # it sways as it settles
            inside = (np.abs(v) < reach * long) & (st["at"].grain[idx] > gone / 3.2 - 0.02)
            bars = ((np.abs(v) * 6 + 0.35 * long) % 1.0) < 0.64
            tone = np.where(bars[:, None], c["bone"], c["clay"] * 0.4)
            rgb[idx] = rgb[idx] * (1 - inside * min(1.0, 1.5 * bright))[:, None] + tone * (inside * bright)[:, None]
    f.light("catch fire", c["ember"], 0.3 + 0.7 * dance)
    f.light("owl", c["amber"], 0.2 + 0.8 * owl)
